# Lean MXFP4 Conversion

[中文说明](README.zh-CN.md) · [Layout and CLI](docs/layout.md) · [Real checkpoint experiment](examples/gpt_oss.json) · [Lean Portfolio](https://github.com/shencebebetterme/lean-portfolio)

Convert a GPT-OSS expert gate/up projection from interleaved MXFP4 rows into
split rows with tiled scales. Check a candidate conversion against the original
checkpoint, including all FP4 nibbles, E8M0 scales, BF16 biases and padding.

**A passing check gives a result for every finite BF16 input vector.** In Lean,
`accepted_bf16` proves that both affine outputs agree for every expert and
live row, even when the target multiplies extra padded columns by arbitrary
finite values. The result uses exact arithmetic. The checker also detects changes
that leave those outputs unchanged, such as a flipped zero sign.

## Replay a real weight conversion offline

After `lake build`, the checker uses only Python's standard library and the
local Lean installation. Both [modified GPT-OSS excerpts](examples/pair/README.md)
contain a complete source file and a separately supplied candidate file.

```sh
lake build
p=examples/pair
python3 -S scripts/check_pair.py --verify-lean "$p/tiled.lean" "$p/tiled.json"
# Expected exit 1 for the local scale-layout error
python3 -S scripts/check_pair.py --verify-lean "$p/row-major.lean" "$p/row-major.json"
```

The positive certificate proves exact recovery and affine output equality
for 10,560 live coefficients. The negative certificate recomputes the map
from source scale byte 320 to target byte 4 and checks the change from 121
to 122. It proves all 32 weights of that group double, including verification
of its unchanged FP4 payload.

Use `--emit-lean` in place of `--verify-lean FILE` to print the checked proof.
Both forms exit 0 for acceptance and 1 for a proved mismatch. Invalid input
or failed verification exits 2. Adding a newline to either request invalidates
its old proof with `certificate mismatch`. The checker only runs regenerated
proof code. [Two-file mode](docs/layout.md#checking-both-images-in-the-kernel)
also accepts your own small Safetensors projections.

## Try a failure that an exact dot product misses

Use Lean 4.35.0 via elan and Python 3.10+ on a local filesystem with hard
links. The default build and tests require only Lean's distribution and
Python's standard library once the toolchain is installed.

```sh
lake build
work=$(mktemp -d)
python3 examples/one_bit.py --out "$work"
lake env lean "$work/Witness.lean"
```

The example changes byte 62 of expert 0's first row from 33 to 49. The high
nibble contains lane 125, whose activation is zero in this probe. Both exact
dot products match. Switching to a vector of BF16 ones exposes an exact
difference of ¼. The full checker needs no test vector to reject the file
and write a short Lean theorem. Given those two byte observations, the
kernel recomputes the addresses and proves rejection independently of all
other bytes. Padding errors need only one observation. File provenance and
byte reads are premises of these certificates.

## Convert and check Safetensors

```sh
d=$(mktemp -d)
python3 scripts/mx.py demo --out "$d"
python3 scripts/mx.py pack "$d/source.safetensors" "$d/copy.safetensors"
python3 scripts/mx.py check "$d/source.safetensors" "$d/copy.safetensors"
python3 scripts/mx.py probe "$d/source.safetensors" "$d/copy.safetensors" --expert 2 --row 1
python3 scripts/mx.py unpack "$d/copy.safetensors" "$d/recovered.safetensors"
```

`demo` writes and checks a deterministic three-expert fixture with both row
and column padding. Point `check` at another producer's file in the same
[profile](docs/layout.md) to validate it without rebuilding a target. Add
`--certificate Witness.lean` to export and replay a proof on a byte mismatch.
Use `probe --bf16 X.raw` to evaluate your own little-endian BF16 vector.
Each output path must be new. The CLI prints one JSON object and exits with
0 for success, 1 for a mismatch or 2 for invalid input or a file error.

The source can contain other tensors. Supply `--layer N` to select a layer
(default 0). All three fields must be in one file. The adapter recognizes the
original and Hugging Face key families. `unpack` verifies canonical padding
before recovering the three source fields with their original-format names.
It omits unrelated tensors and metadata.

## Measured on GPT-OSS 20B

The [pinned experiment](examples/gpt_oss.py) reads layer 0, expert 0 from
[both releases of the checkpoint](https://huggingface.co/openai/gpt-oss-20b/tree/6cee5e81ee83917806bbde320786a8fb61efebee).
The 8,824,320 source bytes matched between releases. We converted all
16,588,800 coefficients, checked all 9,020,160 target bytes against an
independent Python implementation, recovered the original projection and
compared four exact affine results against a rational arithmetic oracle.

Then we deliberately stored the scales in row-major order while declaring
the tiled layout. **236,900 of 529,920 scale bytes differed.** The first
mismatch was at target scale byte 4, a 122 in place of 121.
[Two short proofs](examples/GptOss.lean) show that these observed bytes force
rejection and, given unchanged FP4 data, double every weight in that group.
This error was injected locally.

```sh
# Optional network test. Downloads 17.7 MB of pinned ranges and checks digests.
python3 examples/gpt_oss.py --fetch --compare
```

The full projection stays in temporary files. This repository keeps the
[report](examples/gpt_oss.json) and the small excerpt above. Run
`python3 -S examples/pair_from_gpt_oss.py --fetch` to compare both bundled
records against fresh extractions from the two pinned releases.

## What Lean proves

| Module | Main result |
|---|---|
| [Layout](ModelConversion/Layout.lean) | Physical layouts have two-sided inverses. Every source coordinate has a distinct live destination. |
| [Bytes](ModelConversion/Bytes.lean) | Byte-array construction and the first-failure scan implement their pointwise specifications. |
| [Convert](ModelConversion/Convert.lean) | Preserving live bytes and canonical padding uniquely specifies the packed target. Unpacking recovers the source. |
| [Audit](ModelConversion/Audit.lean) | `audit_iff` gives necessary and sufficient conditions for acceptance, including finite scales and biases. |
| [Witness](ModelConversion/Witness.lean) | `accepted_byte` and `reject_at` connect physical addresses to check results. |
| [Meaning](ModelConversion/Meaning.lean) | `accepted_mlp1` gives exact gate and up outputs in units of 2⁻¹³³ on integer inputs. |
| [Activation](ModelConversion/Activation.lean) | `accepted_bf16` gives exact outputs in units of 2⁻²⁶⁶ on finite BF16 inputs. Padded rows evaluate to zero. |
| [Literal](ModelConversion/Literal.lean) | The kernel checks all six projection fields for acceptance, or a concrete pair of byte reads for rejection. |

The file adapters, input digests, provenance, Lean compiler and runtime are
trusted when applying the proofs to disk files. `check_pair.py` embeds the
six fields as little-endian integers and checks their sizes in the kernel.
The compact `mx.py check --certificate` mode for large files takes the
reported byte observations as premises. The target profile is defined by this
project and uses [NVIDIA's 128 × 4 scale tile](https://nvidia.github.io/cudnn-frontend/mxfp8-scale-factor-128x4-layout/).
It makes no claim of a full vendor ABI, GPU execution, rounded accumulation,
routing, activation or end-to-end model equivalence.

## Validation

```sh
scripts/check.sh
# Optional independent replay with leanexport and Nanoda
python3 -S tests/replay_pair.py
# Optional differential tests with Rust Safetensors, NumPy and ml_dtypes
python3 -m venv .venv
. .venv/bin/activate
python3 -m pip install --only-binary=:all: -r requirements-sdk.txt
scripts/check.sh --sdk
```

The offline suite builds with warnings as errors, checks theorem dependencies
against the standard Lean axiom allowlist, replays the library with
`leanchecker`, compares an independent implementation at tile boundaries,
and exercises malformed files, mutations and certificate replay. The SDK
test decodes every live weight independently and compares exact rational
results for all 66 rows with one BF16 input. All outputs agreed for the
tiled example and 61 changed in the faulty conversion. The GitHub workflow
is manual only.
