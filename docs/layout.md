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
gaps. Tensor names, metadata keys and values must decode to Unicode scalar
values. Dimensions and offsets use unsigned integer literals, so even `-0`
is a header error. Signed zeros in tensor data retain their original bits.
Its header limit is 16 MiB, rank limit 32 and dimension and offset limit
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

## Checking both images in the kernel

After `lake build`, use either input form. The first form supports the
[paired checkpoint examples](../examples/pair/README.md).

```sh
python3 -S scripts/check_pair.py [--row-words] [--emit-lean | --verify-lean FILE] REQUEST.json
python3 -S scripts/check_pair.py [--row-words] [--emit-lean | --verify-lean FILE] SOURCE TARGET [--layer N]
```

A request is a UTF-8 JSON object with unique keys, required nonnegative
integer `layer`, canonical standard base64 strings `source` and `target`
containing full Safetensors files, and an optional `notice` string. Unknown
keys are rejected. Two-file mode makes a deterministic request with default
layer 0 and no notice. Its certificate can differ from one for an envelope
with identical tensors but different metadata or whitespace.

The checker snapshots the input, validates headers, runs `mxraw check`
and regenerates a Lean proof. It compares a supplied certificate byte for
byte to that proof, including SHA-256 digests of the exact request and
both containers. A certificate file is read as data only. The subprocess
receives freshly generated Lean on stdin. All input-dependent source text
is restricted to numeric literals, hexadecimal digests and fixed choices
of field or verdict. The kernel checks the independently extracted fields
of both images. `extents` rules out nonzero high bits beyond their sizes.
Fixed tensor dimensions restore any high zero bytes.

For a small projection, `Literal.accepted` derives the full byte audit from packed
128-bit group and 16-bit bias comparisons, tiled scales, canonical padding
and finiteness. On rejection, `Literal.rejected` derives a discrepancy at a
specific physical slot. The theorem certifies rejection, irrespective of
whether the reported discrepancy is the first one. For a live finite scale
increment of one, the extra `doubled` proof also checks the 16 payload bytes.
See [Literal.lean](../ModelConversion/Literal.lean).

The default and `--verify-lean` modes print a JSON report with three digests.
`--emit-lean` prints the checked proof instead. Exit 0 means acceptance and
1 means a proved mismatch, including with `--emit-lean`. Exit 2 covers invalid
input, including a nonfinite source, file errors, certificate mismatch and
failed Lean replay. An old proof for a valid request with one added newline
yields `certificate mismatch` on stderr and no stdout.

Both modes hold the files and proof in memory and may exceed Lean's resource limits on large projections. A failed replay
never gives a validated result. Container parsing, hashing, the mapping
to little-endian integers and the link to the original model remain external
checks. Unselected tensors are covered by the request digests only.

### Row and tile certificates

If any selected field exceeds 65,536 bytes, the checker switches automatically
to physical word tables. `--row-words` forces this representation on small
fixtures. Use the same choice when verifying. The offline suite exercises
both representations on the same real checkpoint excerpt.

Each table concatenates spans of the input in file order. The kernel checks
the lengths at every join and against the projection shape. The first byte
of each word is its least significant byte. A packed-weight word is one
physical row, a bias word is two bytes, a source scale word is one row and
a target scale word is a complete 512-byte tile. The parser never splits the
branches or transposes scale axes.

[Image.lean](../ModelConversion/Image.lean) proves physical byte addressing.
The checker computes bounds on every word, recomputes mismatch witnesses
and checks the actual packed group before proving doubling. A lane with
nonzero magnitude yields a separate proof of inequality. Doubling a group
of zeros alone does not imply any coefficient changed.

[Whole.lean](../ModelConversion/Whole.lean) proves acceptance from consecutive
row checks. Every FP4 row is compared as one integer, including zero
extension to the padded length. For each group of four scales the kernel
selects a target tile and word, compares the four bytes and accounts for
each padding code. A mask detects the E8M0 all-ones code only at aligned
byte boundaries. The checker verifies finite BF16 biases and zero-padded
rows. `Image.concat` joins subproofs only over adjacent intervals, producing
a theorem for every physical row. `Image.accepted` derives the same byte-level
audit used by `accepted_recovers` and `accepted_bf16`. Zero rows and non-live
group positions are included.

### Full expert replay

Run the following after `lake build`. The first command that invokes Python
requires network access. Omit `--save-full` to discard the local artifacts
after comparison. The retained files use roughly 95 MiB of disk space.

```sh
work=$(mktemp -d)
d="$work/expert"
python3 -S examples/gpt_oss.py --fetch --compare --verify-full --save-full "$d"
python3 -S scripts/check_pair.py --verify-lean "$d/tiled.lean" "$d/source.safetensors" "$d/tiled.safetensors"
# Expect status 1, denoting a verified rejection.
python3 -S scripts/check_pair.py --verify-lean "$d/row-major.lean" "$d/source.safetensors" "$d/row-major.safetensors"
```

The outer experiment compares two releases, checks the independent layout
oracle, replays the accepting and rejecting certificates and compares both
[recorded outcomes](../examples/full.json). It exits successfully only when
the two expected statuses, 0 and 1, are obtained. The individual commands
above use the standard 0/1/2 checker interface. To generate a fresh proof,
replace `--verify-lean FILE` with `--emit-lean` and redirect stdout.

The artifact files represent layer 0, expert 0, repacked into one-expert
containers. They contain every selected coefficient, bias and scale. The
full source and destination image digests cover these complete containers,
including the headers. They do not attest to any unread portion of the
original multi-expert checkpoints. The standalone [short proof](../examples/GptOss.lean)
retains its observation premises. The full check computes those values.

Optional independent checks on the retained files are available locally.

```sh
# Lean export and Nanoda. Regenerate, compare and compile only the generated proof.
python3 -S tests/replay_pair.py --full "$d"
# With the packages in requirements-sdk.txt
python3 -W error tests/pair_sdk.py --full "$d"
```

The SDK test decodes both files with Rust Safetensors, NumPy and ml_dtypes.
It checks every live lane against the expected exponent shift, all bias
rows, zero padding and four exact rational affine probes per target. Only
the tiled target must agree with the source on every lane. The intentionally
incorrect target is compared to a separately reconstructed row-major scale
matrix.
