# Lean MXFP4 Conversion

[中文说明](README.zh-CN.md) · [Layout and CLI](docs/layout.md) · [Real checkpoint experiment](examples/gpt_oss.json) · [LeanFactory](https://github.com/shencebebetterme/LeanFactory)

Convert a GPT-OSS expert gate/up projection from interleaved MXFP4 rows into
split rows with tiled scales. Check a candidate conversion against the original
checkpoint, including all FP4 nibbles, E8M0 scales, BF16 biases and padding.

**A passing check gives a result for every finite BF16 input vector.** In Lean,
`accepted_bf16` proves that both affine outputs agree for every expert and
live row, even when the target multiplies extra padded columns by arbitrary
finite values. The result uses exact arithmetic. The checker also detects changes
that leave those outputs unchanged, such as a flipped zero sign.

The [tensor-parallel loader check](#check-uneven-bf16-shards) also handles
MXFP4 blocks split across ranks. It compares each transposed BF16 weight
and the measured inputs and outputs of a Gloo reduction.

[Replay a proof](https://github.com/shencebebetterme/LeanFactory/blob/main/PROJECTS.md#lean-mxfp4-convert)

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
| [Image](ModelConversion/Image.lean) | Typed physical word tables yield exact field reads, closed rejection and group doubling. |
| [Whole](ModelConversion/Whole.lean) | Checks on adjacent row intervals entail a complete byte audit with both kinds of padding. |
| [Deploy](ModelConversion/Deploy.lean) | Uneven BF16 shards sum to the original affine map on every exact input. A separate theorem checks both observed reductions. |
| [Repartition](ModelConversion/Repartition.lean) | Two accepted partitions of the same source have identical BF16 weight bytes after gathering, including the signs of zeros. |

The file adapters, input digests, provenance, Lean compiler and runtime are
trusted when applying the proofs to disk files. `check_pair.py` embeds both
images as little-endian integers. The full replay covers the three selected
fields per image for one complete expert projection. Header parsing, selecting
the expert from each release and unrelated tensors are outside the proof.
The compact `mx.py check --certificate` mode takes reported byte observations
as premises. The target profile is defined by this
project and uses [NVIDIA's 128 × 4 scale tile](https://nvidia.github.io/cudnn-frontend/mxfp8-scale-factor-128x4-layout/).
It makes no claim of a full vendor ABI, GPU execution, rounded accumulation,
routing, activation or end-to-end model equivalence.

## Check uneven BF16 shards

Three CPU processes load intervals of 21, 53 and 22 columns from a real
GPT-OSS projection. Each reads the intersecting MXFP4 groups with Safetensors,
calls Transformers to unpack and transpose, and applies its own input slice.
Only rank 0 adds the bias. Gloo sums the partial results.

In the [faulty run](examples/shards/misaligned.json), our loader rounded column
21 down to the start of its byte. **99 of 192 BF16 words changed.** With
an all-ones input, every rank's partial sums and both final outputs still
matched the good run. A basis vector at column 21 changed both outputs.
Rank 1 loaded +1/32 for its first coefficient instead of −3/64.

```sh
lake build
out=$(mktemp -d)
p=examples/shards
python3 -S scripts/check_shards.py "$p/split.json" --write "$out/Proof.lean"
python3 -S scripts/check_shards.py "$p/split.json" --verify "$out/Proof.lean"
# Expected exit 1 for the checked refusal
python3 -S scripts/check_shards.py "$p/misaligned.json" --write "$out/Failure.lean"
```

A second [accepted run](examples/shards/alternate.json) starts rank 1 inside
the next group at column 33. Each request contains all four Safetensors
files and both probes. The [offline checker](scripts/check_shards.py)
proves equality for arbitrary integer vectors from the physical weights,
with a specialization to finite BF16 inputs. The negative proof checks
the 99 word differences, including one change of zero sign alone, and
refutes universal equality. This is a local fault injection.

See the [record format and CPU reproduction](docs/shards.md) for the
exact arithmetic, trust assumptions, limits, three-process capture and
320-window differential test. A replay needs only Lean and Python's
standard library. Exit 0 means acceptance, 1 a proved refusal and 2 a
malformed request, stale certificate or verification failure.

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
also accepts your own Safetensors projections. The full expert example below uses that mode.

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

We deliberately wrote the scales in row-major order while declaring the
tiled layout. The first discrepancy was at target scale byte 4. The kernel
finds 121 at source scale byte 5,760 and 122 at target byte 4. It checks
the unchanged 16-byte group at source offset 92,160 and target offset 47,104,
proves that all 32 weights double and proves that lane 0 actually changes.
This fault was injected locally.

### Replay both full expert certificates

```sh
# Optional network test. Fetches 17.7 MB of pinned ranges across two releases.
python3 -S examples/gpt_oss.py --fetch --compare --verify-full
```

The kernel checks the positive conversion over all 5,760 rows and proves
exact source recovery and output equality for every finite BF16 vector.
The negative proof recomputes the byte reads and the group comparison from
the two complete projection images. Neither proof assumes the observed
byte values. Each proof is about 35 MiB. Allow several minutes and a few
GiB of RAM. The [full replay report](examples/full.json) records hashes for
reproducibility. The script regenerates and checks both full proofs before
comparing the report.

Add `--save-full NEW_DIRECTORY` to keep the three Safetensors files and
two proofs. They support [offline verification](docs/layout.md#full-expert-replay),
including independent checks with Nanoda and the SDKs. With Rust Safetensors,
NumPy and ml_dtypes we checked every decoded weight. The fault changed
236,900 of 529,920 scales and **6,176,186 of 16,588,800 live weights**.
Lane 0 of the affected group changed from −3/64 to −3/32. These counts
come from the differential test.

Without `--verify-full` the script runs the original
[checkpoint experiment](examples/gpt_oss.json). Its [short proofs](examples/GptOss.lean)
condition rejection on two observed bytes and doubling on an unchanged
payload. Run `python3 -S examples/pair_from_gpt_oss.py --fetch` to compare
the bundled small requests against fresh extractions.


## Validation

```sh
scripts/check.sh
# Optional independent replay with leanexport and Nanoda
python3 -S tests/replay_pair.py
python3 -S tests/replay_shards.py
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
