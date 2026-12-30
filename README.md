# Lean MXFP4 Conversion

Check a GPT-OSS expert projection against its original MXFP4 checkpoint after repacking, padding or sharding.

[中文说明](README.zh-CN.md) · [Shard replay](#check-uneven-bf16-shards) · [Layout and CLI](docs/layout.md) · [LeanFactory](https://github.com/shencebebetterme/LeanFactory)

> **An all-ones test missed changes to 99 of 192 BF16 words.**

A GPT-OSS shard can start halfway through an MXFP4 byte. Check your tensor-parallel loader against the source columns before deployment. Here a one-column shift preserved every rank’s partial sums for all ones, yet changed both outputs when only column 21 was active.

## Check uneven BF16 shards

Run from the repository root with Lean 4.35.0, Python 3.10+ (standard library only) and a filesystem that supports hard links. Both records contain the source and three rank files, so replay needs no model download or distributed runtime.

```sh
lake build ModelConversion.Deploy
out=$(mktemp -d)
p=examples/shards
python3 -S scripts/check_shards.py "$p/split.json" \
  --write "$out/Proof.lean"
python3 -S scripts/check_shards.py "$p/split.json" \
  --verify "$out/Proof.lean"

# Counterexample, expected exit 1
python3 -S scripts/check_shards.py "$p/misaligned.json" \
  --write "$out/Failure.lean"
```

| GPT-OSS 20B excerpt | `word_mismatches` | `ones_changes` | `basis_changes` | Exit |
|---|---:|---:|---:|---:|
| [Correct split](examples/shards/split.json) | 0 | 0 | 0 | `0` |
| [Misaligned start](examples/shards/misaligned.json) | **99** | 0 | **2** | `1` |

The last command writes a refusal certificate and reports `weight_mismatch` at `rank=1`, `local_k=0`, `global_k=21`. Of the 99 differences, 98 changed a value and one changed only the sign of zero. Exit `2` indicates an input, certificate or verification error.

**Which columns shifted?** Our [test loader](scripts/capture_shards.py) deliberately paired activations `[21, 74)` with weights `[20, 73)`. Rank 1 read the low nibble for column 20 in place of the high nibble for column 21. Its first coefficient changed from −3/64 to +1/32. When slicing the decoded group, keep the full offset `start % 32`, even when it is odd.

**Why is `probes_match` true in both runs?** The [checker](scripts/check_shards.py) can reproduce each run’s measurements from its files. The fields `ones_changes` and `basis_changes` count outputs that differ from the source on all ones and on the unit vector at index 21, respectively.

Three CPU processes used Safetensors and Transformers to load and transpose 21, 53 and 22 columns. Rank 0 added the bias. Gloo summed the partial results.

[Lean](ModelConversion/Deploy.lean) derives equality for every integer input from complete column coverage, matching weights and a single bias contribution. This extends to finite BF16 inputs under exact arithmetic. In the faulty run the unit vector disproves universal equality. The proof trusts file extraction, rank order and input slices. Floating-point reduction in general and Gloo internals are outside its scope.

A [second valid split](examples/shards/alternate.json) starts rank 1 at column 33. The [record and capture guide](docs/shards.md) covers the three-process run, size limits and 320-window differential test.

## What Lean proves

The [packed conversion](#replay-a-real-weight-conversion-offline) splits interleaved GPT-OSS gate/up rows and tiles the scales. Check a candidate against the source down to each FP4 nibble, E8M0 scale, BF16 bias and padding byte. Even a changed zero sign can fail the check. For an accepted pair, `accepted_bf16` proves exact agreement on live rows for every finite BF16 input, including arbitrary finite values in the extra padded columns.

[Real checkpoint experiment](examples/gpt_oss.json) · [Replay a proof](https://github.com/shencebebetterme/LeanFactory/blob/main/PROJECTS.md#lean-mxfp4-convert)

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
