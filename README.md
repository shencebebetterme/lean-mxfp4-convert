# Lean Model Conversion

Repack an interleaved GPT-OSS MXFP4 gate/up projection into separate halves
with tiled scales. Verify every packed coefficient, scale and bias byte before
accepting a converted artifact.

See the [physical layout and raw CLI](docs/layout.md) and
[the exact affine-row theorem](ModelConversion/Meaning.lean). Run
`scripts/check.sh` with Lean 4.35.0 for the build, examples, dependency audit
and kernel replay. The proofs start at length-checked buffers. File transport,
runtime dispatch and floating-point accumulation are outside this boundary.
