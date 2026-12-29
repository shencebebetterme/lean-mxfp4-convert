"""Instantiate the library's byte theorem on two freshly issued records."""

from hashlib import sha256

import check_shards as checker
from tensors import require


def _embed(name, raw):
    record = checker.parse(raw)
    report = checker.analyze(record)
    require(report["accepted"], "both partitions must be accepted")
    report["sha256"] = sha256(raw).hexdigest()
    proof = checker.certificate(record, report).decode()
    # Only the local issuer supplies code. Keep imports at module scope.
    body = proof.replace("import ModelConversion.Deploy\n", "")
    return f"namespace {name}\n{body}\nend {name}\n"


def verify_repartition(first, second):
    proof = "import ModelConversion.Repartition\n"
    proof += _embed("First", first) + _embed("Second", second)
    proof += """
open ModelConversion.Deploy

theorem newWorldSize : First.ShardReplay.sample.shards.length ≠
    Second.ShardReplay.sample.shards.length := by decide +kernel

theorem preserved (r : First.ShardReplay.sample.shape.SrcBias) :
    rowBytes r First.ShardReplay.sample.shards = rowBytes r Second.ShardReplay.sample.shards :=
  repartition (fields First.ShardReplay.checked) (fields Second.ShardReplay.checked) rfl rfl r
"""
    checker.kernel(proof.encode())
