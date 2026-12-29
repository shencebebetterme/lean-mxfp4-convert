"""Optional Nanoda check of every public theorem in each fresh shard certificate."""

import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

from replay_pair import ROOT, lake, require


def verify(name, failure):
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        config = work / "config.json"
        config.write_text(json.dumps(dict(use_stdin=True, pp_to_stdout=True,
                          permitted_axioms=["propext", "Quot.sound", "Classical.choice"],
                          unpermitted_axiom_hard_error=True, nat_extension=True,
                          string_extension=True, print_success_message=True)))
        module = "RankReplay"
        proof = work / f"{module}.lean"
        cmd = [sys.executable, "-S", ROOT / "scripts/check_shards.py",
               ROOT / f"examples/shards/{name}.json", "--write", proof]
        require(subprocess.run(cmd, cwd=ROOT).returncode == int(failure), "unexpected verdict")
        # A private directory receives only the issuer's new output.
        lake("lean", "--trust=0", "-s64000", "-DwarningAsError=true", f"--root={tmp}",
             "-o", proof.with_suffix(".olean"), proof)
        roots = ["ShardReplay." + line.split()[1] for line in proof.read_text().splitlines()
                 if line.startswith("theorem ")]
        required = ["measured", "reduced", *(["rejected", "changed", "collision", "discrepancy"]
                                            if failure else ["checked", "result", "bf16Inputs"])]
        require(all("ShardReplay." + t in roots for t in required), "missing theorem")
        stream = lake("leanexport", module, "--", *roots, capture_output=True,
                      env={**os.environ, "LEAN_PATH": tmp})
        require(not stream.stderr, "Lean export failed")
        lake("nanoda_bin", config, input=stream.stdout)


if __name__ == "__main__":
    verify("split", False)
    verify("alternate", False)
    verify("misaligned", True)
