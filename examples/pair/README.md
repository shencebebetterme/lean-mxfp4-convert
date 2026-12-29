# Modified GPT-OSS 20B excerpts

The [upstream OpenAI model](https://huggingface.co/openai/gpt-oss-20b/tree/6cee5e81ee83917806bbde320786a8fb61efebee)
provides the source weights under its [Apache 2.0 license](https://huggingface.co/openai/gpt-oss-20b/blob/6cee5e81ee83917806bbde320786a8fb61efebee/LICENSE).
A copy of the license is in [LICENSE](../../LICENSE).

We took layer 0, expert 0, rows 0 through 65, groups 0 through 4 and the
corresponding biases. We wrote a new single-expert Safetensors source and
two local conversions with 128 rows and 8 groups. All coordinates are
zero-based. The generated Lean files encode the same modified excerpts.

* [tiled.json](tiled.json) contains the source and a target produced by an
  independent [Python implementation](../../tests/reference.py). The
  [certificate](tiled.lean) proves acceptance, exact affine output equality
  and source field recovery.
* [row-major.json](row-major.json) contains the same source and an intentionally
  incorrect target. We stored the scale matrix in row-major order, keeping
  its tiled descriptor. This changes 387 of 1,024 scale bytes. The
  [certificate](row-major.lean) proves failure and a factor of two for
  all 32 weights in the first disagreeing group. The error is local to
  this test.

To regenerate the source excerpt from both pinned releases and compare the
two complete requests, run from the project root with internet access.

```sh
python3 -S examples/pair_from_gpt_oss.py --fetch
```

[Offline replay instructions](../../README.md) · [离线复验说明](../../README.zh-CN.md)
