"""Produce a conditional kernel-checked rejection proof for a differing byte."""

import os
import subprocess
import tempfile
from pathlib import Path

from tensors import require


def render(dims, report):
    field = {"w13_blocks": "blocks", "w13_scales": "scales", "w13_bias": "bias"}[report["field"]]
    src = report["source_byte"]
    dst = report["byte"]
    wanted, got = report["expected"], report["actual"]
    e, h, g = dims.args
    for n in [dst, wanted, got, e, h, g] + ([] if src is None else [src]):
        require(type(n) is int and n >= 0, "invalid witness value")
    require(wanted <= 255 and got <= 255, "invalid observed byte")
    requirement = ""
    slot = "none"
    evidence = "rfl"
    if src is not None:
        requirement = f"    (source : a.{field}.get ⟨{src}, by decide⟩ = {wanted})\n"
        slot = f"(some ⟨{src}, by decide⟩)"
        evidence = "source"
    return f"""import ModelConversion

/-! Byte offsets refer to fields, starting at zero. File provenance and
the observed byte(s) are external premises. -/

open ModelConversion
namespace ConversionWitness

abbrev shape : Shape := ⟨{e}, {h}, {g}⟩

theorem reject (a : Source shape) (t : Target shape)
{requirement}    (target : t.{field}.get ⟨{dst}, by decide⟩ = {got}) :
    audit a t ≠ none :=
  reject_at (s := shape) .{field} ⟨{dst}, by decide⟩ {slot}
    {wanted} {got} (by decide +kernel) (by decide) a t {evidence} target

#print axioms reject
end ConversionWitness
"""


def replay(dims, report, out):
    root = Path(__file__).resolve().parents[1]
    with tempfile.TemporaryDirectory(dir=out.parent.resolve(), prefix=".witness-") as folder:
        path = Path(folder) / "Witness.lean"
        path.write_text(render(dims, report), encoding="utf-8")
        result = subprocess.run(
            ["lake", "env", "lean", "-DwarningAsError=true", path],
            cwd=root,
            check=False,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
        )
        require(result.returncode == 0, f"Lean rejected the witness\n{result.stdout}")
        os.link(path, out)
