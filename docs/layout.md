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

## Raw command

Build with Lean 4.35.0 using `lake build`. The files named above are
the entire contents of one input or output field directory.

```sh
.lake/build/bin/mxraw pack E H G source-dir new-target-dir
.lake/build/bin/mxraw check E H G source-dir target-dir
.lake/build/bin/mxraw unpack E H G target-dir new-source-dir
.lake/build/bin/mxraw probe E H G source-dir target-dir EXPERT SOURCE_ROW
```

Use fresh directories for the outputs. `unpack` checks the recovered source
and its canonical padding before writing. `check` examines weights first,
then scales, then biases. The first discrepancy in a field is in physical byte
order. Byte offsets are relative to each field. A null source offset denotes
padding, where there is no corresponding source byte. The CLI limits the
padded packed-weight field to 1 GiB. Inputs must be trusted local files.

`probe` computes one exact dot plus bias with activation
`x[k] = (k % 251) − 125`, including nonzero activations in the padded part.
Integers in its JSON reply are multiples of 2⁻¹³³, the smallest positive BF16
subnormal. A passing probe only compares one output. Use `check` for the proof's
full preconditions. Exit codes are 0 for success, 1 for a discrepancy, and 2
for invalid input or file errors.
