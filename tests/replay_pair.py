"""Optional independent replay using Lean's export tool and Nanoda."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import check_pair
from tensors import require


def lake(*args, **opts):
    return subprocess.run(["lake", "env", *args], cwd=ROOT, check=True, **opts)


def replay(work, config, name, status, module, theorems, full):
    if full is None:
        case = ROOT / "examples/pair" / f"{name}.json"
        supplied = case.with_suffix(".lean")
        raw = case.read_bytes()
    else:
        supplied = full / f"{name}.lean"
        raw = check_pair.bundle((full / "source.safetensors").read_bytes(),
                                (full / f"{name}.safetensors").read_bytes(), 0)
        if status:
            theorems += ["coordinates", "changed"]
    code, _, generated = check_pair.regenerate(raw)
    require(code == status, "unexpected checker verdict")
    require(generated == supplied.read_bytes(), "certificate mismatch")
    proof = work / f"{module}.lean"
    proof.write_bytes(generated)
    lake("lean", "-j4", "-DwarningAsError=true", "-R", work, "-o", proof.with_suffix(".olean"), proof)
    roots = ["CheckedPair." + t for t in ["extents", "decision", *theorems]]
    stream = lake("leanexport", module, "--", *roots, capture_output=True,
                  env={**os.environ, "LEAN_PATH": str(work)})
    require(not stream.stderr, f"Lean export failed: {stream.stderr!r}")
    lake("nanoda_bin", config, input=stream.stdout)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--full", type=Path, help="directory produced by gpt_oss.py --save-full")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp)
        cfg = path / "config.json"
        cfg.write_text(json.dumps(dict(use_stdin=True, pp_to_stdout=True,
                       permitted_axioms=["propext", "Quot.sound", "Classical.choice"],
                       unpermitted_axiom_hard_error=True, nat_extension=True,
                       string_extension=True, print_success_message=True)))
        replay(path, cfg, "tiled", 0, "Tiled", ["outputs", "recovered"], args.full)
        replay(path, cfg, "row-major", 1, "RowMajor", ["witness", "scaleSlot", "doubled"], args.full)
