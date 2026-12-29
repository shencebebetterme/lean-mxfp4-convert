# Split MXFP4 profile v1

The profile models one fused experts' first projection. It borrows a tiled scale
layout from [NVIDIA's scale-factor guide](https://nvidia.github.io/cudnn-frontend/mxfp8-scale-factor-128x4-layout/).
Its complete three-field ABI is defined here. Confirm all three fields and
padding before using a particular runtime. No compatibility with a vendor
kernel is assumed.

## Shapes and physical order

The input follows [the GPT-OSS loader](https://github.com/openai/gpt-oss/blob/main/gpt_oss/torch/weights.py)
and the even/odd GLU split in [model.py](https://github.com/openai/gpt-oss/blob/main/gpt_oss/torch/model.py).
Use E experts, H live rows per branch, and G groups of 32 coefficients along
the reduction axis. All dimensions are positive. Define P = 64 ⌈H/64⌉ and
C = 4 ⌈G/4⌉. All shapes below are row-major and all coordinates zero-based.

| Field | Source shape | Target shape | Target padding |
|---|---|---|---|
| blocks.raw | U8 [E,2H,G,16] | U8 [E,2P,C,16] | 0 |
| scales.raw | U8 [E,2H,G] | U8 [E,2P/128,C/4,32,4,4] | 127 |
| bias.raw | BF16 [E,2H] | BF16 [E,2P] | two zero bytes |

For live row i in the source, the target row r is i/2 (integer division)
for even i and P + ⌊i/2⌋ for odd i. Expert e and group g stay unchanged.
The two bytes of each bias are little-endian. Scale (e,r,g) lives at
`[e,r//128,g//4,r%32,(r%128)//32,g%4]`. The packed weights have 16 bytes
per group. The low four bits of a byte come before the high four bits.
E8M0 code 255 and BF16 all-ones exponents are rejected. Signed zero bits
are compared exactly, even though positive and negative zeros tie in
the mathematical interpretation.

## Safetensors command

Use `python3 scripts/mx.py` from the repository root after `lake build`.

```sh
python3 scripts/mx.py demo --out DIRECTORY
python3 scripts/mx.py pack SOURCE TARGET [--layer N]
python3 scripts/mx.py check SOURCE TARGET [--layer N] [--certificate Witness.lean]
python3 scripts/mx.py probe SOURCE TARGET --expert E --row I [--layer N] [--bf16 X.raw]
python3 scripts/mx.py unpack TARGET RECOVERED
```

`N` defaults to zero. `I` is the interleaved source row and `E` is the expert
index for a probe. Use nonnegative decimal indices. `SOURCE`, `TARGET` and
`RECOVERED` are single [Safetensors](https://github.com/safetensors/safetensors)
files. Use new paths in existing directories for file outputs. The adapter
publishes them via a hard link from a temporary file on the same filesystem.
The raw subprocess uses extra temporary disk for both projections.

For a selected layer `N`, supply a complete set from one of these families.

| Raw field | Original prefix `block.N.mlp.` | HF prefix `model.layers.N.mlp.experts.` | Target name |
|---|---|---|---|
| blocks.raw | mlp1_weight.blocks | gate_up_proj_blocks | w13_blocks |
| scales.raw | mlp1_weight.scales | gate_up_proj_scales | w13_scales |
| bias.raw | mlp1_bias | gate_up_proj_bias | w13_bias |

The target must contain exactly those three tensors and five metadata
keys. `profile` is `split-mxfp4-v1`. The other values are canonical decimal
strings `layer=N`, `experts=E`, `width=H` and `groups=G`. Unrelated tensors
are allowed in the source. Ambiguous naming families are rejected.
`unpack` accepts only canonical targets and emits a three-tensor file using
the original names, independent of the source's naming family.

The Python adapter supports a restricted subset of Safetensors. It checks
length, UTF-8 JSON object headers with unique keys, string metadata values,
exact tensor descriptors and contiguous data intervals with no overlap or
gaps. Its header limit is 16 MiB, rank limit 32 and dimension and offset limit
2⁶³ − 1. The supported types are BOOL, byte-aligned signed and unsigned
integers up to 64 bits, BF16, F16, F32 and F64. Each selected tensor must use
the exact dtype and shape above. There is no shard-index resolution,
re-quantization or automatic dtype conversion. The tool assumes stable local
files and a trusted installation. The adapter and filesystem are outside
the formal proof.

### Deterministic fixture for independent readers

`demo` produces `source.safetensors` and `target.safetensors` in the given
directory with E = 3, H = 3, G = 5, P = 64, C = 8. It reports the result of
a full `check` on layer 0. The field counts exclude container headers.

```json
{"ok":true,"mode":"check","layer":0,"experts":3,"width":3,"groups":5,
 "rows":128,"groups_padded":8,"live_coefficients":2880,"target_bytes":52992}
```

For expert e and source row i the little-endian BF16 word is
`0x3e80 + 16*(6*e+i)`. Group g has scale code
`126 + ((e+2*i+g) % 3)`. Its lane k has E2M1 code
`(2*(e+1)+3*i+g+k) % 16`. The magnitudes for the low three bits are
0, ½, 1, 1½, 2, 3, 4, 6. The fourth bit selects the sign. Multiply the
signed magnitude by `2^(scale−127)` for the exact value.

### Failure diagnostics

The adapter uses the same exit codes as the raw executable. Byte offsets in
a mismatch are relative to their fields. `row` refers to the target row and
`group` is null for a bias. A missing `source_byte` (JSON null) indicates
padding. In the following example a weight nibble changed in expert 0.

```json
{"ok":false,"error":"byte_mismatch","layer":0,"field":"w13_blocks",
 "byte":62,"expected":33,"actual":49,"expert":0,"row":0,"group":3,
 "source_byte":62,"padding":false}
```

`--certificate` only writes a file when `check` finds a byte discrepancy.
It runs Lean before exporting the theorem and adds the certificate path to
the JSON. The certificate assumes the byte reads. Lean verifies the address
relation, fill rule, differing values and implication that the checker rejects.
It does not assert where the observations came from or that the mismatch is
the first one.

## Raw command

Build with Lean 4.35.0 using `lake build`. The files named above are
the entire contents of one input or output field directory.

```sh
.lake/build/bin/mxraw pack E H G source-dir new-target-dir
.lake/build/bin/mxraw check E H G source-dir target-dir
.lake/build/bin/mxraw unpack E H G target-dir new-source-dir
.lake/build/bin/mxraw probe E H G source-dir target-dir EXPERT SOURCE_ROW [X.raw]
```

Use fresh directories for the outputs. `unpack` checks the recovered source
and its canonical padding before writing. `check` examines weights first,
then scales, then biases. The first discrepancy in a field is in physical byte
order. Byte offsets are relative to each field. A null source offset denotes
padding, where there is no corresponding source byte. The CLI limits the
padded packed-weight field to 1 GiB. Inputs must be trusted local files.

`probe` computes one exact dot plus bias. With no activation file it uses
`x[k] = (k % 251) − 125`, including nonzero activations in the padded part.
Integers in this reply are multiples of 2⁻¹³³, the smallest positive BF16
subnormal.

To use your own activations, supply one raw file containing either 32G or
32C consecutive finite little-endian BF16 values. The shorter form is padded
with positive zeros. The full form exercises arbitrary padded activations.
The JSON now includes `"tick_exponent": -266`. Each product is a multiple of
2⁻²⁶⁶. The exact bias is converted to the same units before addition.
`source_ticks` and `target_ticks` are signed decimal strings in both modes.
No product or sum is rounded to a machine floating-point type.

A passing probe only compares one output. Use `check` for the proof's full
preconditions. Exit codes are 0 for success, 1 for a discrepancy, and 2 for
invalid input or file errors.
