"""Optional independent replay using Lean's export tool and Nanoda."""

import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from tensors import require


def lake(*args, **opts):
    return subprocess.run(["lake", "env", *args], cwd=ROOT, check=True, **opts)


def replay(work, config, name, status, module, theorems):
    case = ROOT / "examples/pair" / f"{name}.json"
    generated = subprocess.run([sys.executable, "-S", ROOT / "scripts/check_pair.py",
                                "--emit-lean", case], stdout=subprocess.PIPE)
    require(generated.returncode == status, "unexpected checker verdict")
    require(generated.stdout == case.with_suffix(".lean").read_bytes(), "certificate mismatch")
    proof = work / f"{module}.lean"
    proof.write_bytes(generated.stdout)
    lake("lean", "-DwarningAsError=true", "-R", work, "-o", proof.with_suffix(".olean"), proof)
    roots = ["CheckedPair." + t for t in ["extents", "decision", *theorems]]
    stream = lake("leanexport", module, "--", *roots, capture_output=True,
                  env={**os.environ, "LEAN_PATH": str(work)})
    require(not stream.stderr, f"Lean export failed: {stream.stderr!r}")
    lake("nanoda_bin", config, input=stream.stdout)


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp)
        cfg = path / "config.json"
        cfg.write_text(json.dumps(dict(use_stdin=True, pp_to_stdout=True,
                       permitted_axioms=["propext", "Quot.sound", "Classical.choice"],
                       unpermitted_axiom_hard_error=True, nat_extension=True,
                       string_extension=True, print_success_message=True)))
        replay(path, cfg, "tiled", 0, "Tiled", ["outputs", "recovered"])
        replay(path, cfg, "row-major", 1, "RowMajor", ["witness", "scaleSlot", "doubled"])
